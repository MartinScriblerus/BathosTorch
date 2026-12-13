"""Sound search used by the API and by Agent 3 (corpus close-reader)."""

from __future__ import annotations

import hashlib
import re
from collections import Counter
from typing import Any, Mapping, Optional

import literary_works
import prosody_analyzer
import scriblerus_search
from sqlalchemy import text as sql_text


def _sound_near_self(
    query: str,
    candidate: str,
    *,
    query_analysis: Optional[Mapping[str, Any]] = None,
) -> bool:
    """Reject exact/near-copy Sound hits, including phonetic near-copies."""
    if scriblerus_search.normalize_for_dedupe(query) == scriblerus_search.normalize_for_dedupe(candidate):
        return True
    if scriblerus_search.text_overlap_ratio(query, candidate) >= 0.75:
        return True

    def words(text: str) -> Counter[str]:
        return Counter(re.findall(r"[a-zA-Z']+", (text or "").lower()))

    a, b = words(query), words(candidate)
    union = set(a) | set(b)
    token_jaccard = (
        sum(min(a.get(k, 0), b.get(k, 0)) for k in union)
        / sum(max(a.get(k, 0), b.get(k, 0)) for k in union)
        if union
        else 0.0
    )
    if token_jaccard >= 0.75:
        return True

    qseq = list((query_analysis or {}).get("phone_seq") or [])
    cseq = prosody_analyzer.content_phone_sequence(candidate)
    qa = Counter(
        f"{qseq[i]}|{qseq[i + 1]}"
        for i in range(len(qseq) - 1)
        if qseq[i] != "#" and qseq[i + 1] != "#"
    )
    cb = Counter(
        f"{cseq[i]}|{cseq[i + 1]}"
        for i in range(len(cseq) - 1)
        if cseq[i] != "#" and cseq[i + 1] != "#"
    )
    p_union = set(qa) | set(cb)
    phone_jaccard = (
        sum(min(qa.get(k, 0), cb.get(k, 0)) for k in p_union)
        / sum(max(qa.get(k, 0), cb.get(k, 0)) for k in p_union)
        if p_union
        else 0.0
    )
    return token_jaccard >= 0.45 and phone_jaccard >= 0.82


def _resolve_sound_ranker(req) -> Optional[dict[str, Any]]:
    """Active-round ranker for Ask-adjacent Sound — not Explore-from-line.

    Explore (``from_line=True``) must stay on the legacy poetic scorer unless
    the client passes an explicit ``sound_ranker`` (Train smoke-test). Auto-
    applying a couplet-fit ranker collapses Explore into partial-phone dumps
    the same way auto weights did.
    """
    override = getattr(req, "sound_ranker", None)
    if isinstance(override, Mapping) and override.get("weights"):
        return dict(override)
    if bool(getattr(req, "from_line", False)):
        return None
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


def run_sound_search(db, req) -> dict[str, Any]:
    """Phonetic search over the Scriblerus tables. `req` is attribute-shaped (Pydantic or SimpleNamespace)."""
    import literary_works
    import prosody_analyzer
    from sqlalchemy import text as sql_text

    from_line = bool(getattr(req, "from_line", False))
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
    # Default: keep candidates near a single verse line, not a pasted couplet.
    unit_syls = [int(a.get("syllable_count") or 0) for a in unit_analyses]
    q_syl = sorted(unit_syls)[len(unit_syls) // 2] if unit_syls else 0
    max_syllables = req.max_syllables if req.max_syllables is not None else (q_syl + 2 if q_syl else None)
    min_syllables = req.min_syllables if req.min_syllables is not None else (
        max(1, q_syl - 2) if q_syl >= 4 else None
    )
    # Repeated-word queries are long; matching cascades are often shorter.
    if cascade_query and req.min_syllables is None:
        min_syllables = 6
    candidate_pool = max(req.limit * 10, 200)
    # Hard cap scoring work — full-corpus phonetic re-analysis overheats 8GB machines.
    MAX_SCORE = 2500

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
        phonetic = max(phonetics) if from_line else (
            sum(phonetics) / len(phonetics) if phonetics else 0.0
        )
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
        return score, phonetic, lexical, name_echo, match_span, poetic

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
            score, phonetic, lexical, name_echo, match_span, poetic = _score_candidate(hit['text'], hit, hit['table'])
            if lexical < 0.5 and name_echo < 0.55:
                continue
            key = (hit['table'], hit['id'])
            if key in seen_keys or key == exclude_key:
                continue
            if _sound_near_self(req.query, hit['text'], query_analysis=query_analysis):
                continue
            seen_keys.add(key)
            scored_count += 1
            scored_results.append({
                'table': hit['table'],
                'id': hit['id'],
                'source': hit['source'],
                'category': hit['category'],
                'text': hit['text'],
                'match_text': match_span,
                'similarity': score,
                'meter': hit.get('meter'),
                'syllable_count': hit.get('syllable_count'),
                'stress_notation': hit['stress_notation'],
                '_phonetic': phonetic,
                '_lexical': lexical,
                '_name_echo': name_echo,
                '_poetic': poetic,
            })

    for table_name, text_field in tables:
        if scored_count >= MAX_SCORE:
            break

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
        # Explore-from-line: do not walk ORDER BY id (always early works first).
        sample_salt = hashlib.md5((req.query or "").encode("utf-8")).hexdigest()[:16]

        while scored_count < MAX_SCORE:
            batch_params = {**params, "lim": BATCH, "off": offset}
            if from_line:
                batch_params["salt"] = sample_salt
                order_sql = "ORDER BY md5(id::text || :salt)"
            else:
                order_sql = "ORDER BY id"
            query_sql = f"""
                SELECT id, source, category, {text_field} AS text,
                       meter, syllable_count, stress_notation
                FROM {table_name}
                WHERE {where_clause}
                {order_sql}
                LIMIT :lim OFFSET :off
            """
            rows = db.execute(sql_text(query_sql), batch_params).fetchall()
            if not rows:
                break

            for row in rows:
                if scored_count >= MAX_SCORE:
                    break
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
                score, phonetic, lexical, name_echo, match_span, poetic = _score_candidate(text_content, row_map, table_name)
                phonetic_floor = 0.52 if from_line else (0.50 if cascade_query else 0.55)
                if from_line:
                    if phonetic < phonetic_floor:
                        continue
                elif phonetic < phonetic_floor and lexical < 0.5 and name_echo < 0.55:
                    continue
                seen_keys.add(key)
                scored_count += 1
                scored_results.append({
                    'table': table_name,
                    'id': row_map['id'],
                    'source': row_map['source'],
                    'category': row_map['category'],
                    # Keep the original corpus formatting for the shared UI;
                    # cleaned text is used only for Sound gates and scoring.
                    'text': display_text,
                    'match_text': match_span,
                    'similarity': score,
                    'meter': row_map['meter'],
                    'syllable_count': row_map['syllable_count'],
                    'stress_notation': row_map['stress_notation'],
                    '_phonetic': phonetic,
                    '_lexical': lexical,
                    '_name_echo': name_echo,
                    '_poetic': poetic,
                })

            offset += len(rows)
            if len(rows) < BATCH:
                break

        # Some verse imports split one metrical line across adjacent rows
        # (e.g. "True wit is nature" / "to advantage dressed;"). The normal
        # syllable filter excludes both fragments before scoring. Reconstruct
        # adjacent same-work fragments that become one in-range verse line.
        if (
            table_name in {"poem_nodes", "play_nodes"}
            and min_syllables
            and max_syllables
            and scored_count < MAX_SCORE
        ):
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
                  AND a.syllable_count < :min_syl
                  AND b.syllable_count < :min_syl
                  AND a.syllable_count + b.syllable_count >= :min_syl
                  AND a.syllable_count + b.syllable_count <= :max_syl
                ORDER BY a.id
            """
            fragment_params = {
                **params,
                "min_syl": min_syllables,
                "max_syl": max_syllables,
            }
            fragment_rows = db.execute(
                sql_text(fragment_sql), fragment_params
            ).fetchall()
            for fragment in fragment_rows:
                if scored_count >= MAX_SCORE:
                    break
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
                score, phonetic, lexical, name_echo, match_span, poetic = (
                    _score_candidate(
                        combined,
                        {
                            "stress_notation": analysis["stress_notation"],
                            "syllable_count": analysis["syllable_count"],
                            "meter": analysis["meter"],
                        },
                        table_name,
                    )
                )
                phonetic_floor = 0.52 if from_line else (
                    0.50 if cascade_query else 0.55
                )
                if (
                    (from_line and phonetic < phonetic_floor)
                    or (
                        not from_line
                        and phonetic < phonetic_floor
                        and lexical < 0.5
                        and name_echo < 0.55
                    )
                ):
                    continue
                seen_keys.add(key)
                scored_count += 1
                scored_results.append({
                    "table": table_name,
                    "id": int(fragment_map["id"]),
                    "source": fragment_map["source"],
                    "category": fragment_map["category"],
                    "text": combined,
                    "match_text": match_span,
                    "similarity": score,
                    "meter": analysis["meter"],
                    "syllable_count": analysis["syllable_count"],
                    "stress_notation": analysis["stress_notation"],
                    "_phonetic": phonetic,
                    "_lexical": lexical,
                    "_name_echo": name_echo,
                    "_poetic": poetic,
                })

        if len(scored_results) > candidate_pool * 4:
            scored_results = scriblerus_search.rank_by_relation(
                scored_results, (req.relation or "similar").lower(), candidate_pool * 2
            )

    total_candidates = len(scored_results)
    relation = (req.relation or "similar").lower()
    has_name_hits = any((r.get("_lexical") or 0) >= 0.5 for r in scored_results)
    phonetic_floor = 0.52 if from_line else (0.50 if cascade_query else 0.55)
    if from_line:
        scored_results = [
            r for r in scored_results
            if (r.get("_phonetic") or 0) >= phonetic_floor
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
        "ranked_by": "sound_score_pass_b" if from_line else "sound_score",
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
