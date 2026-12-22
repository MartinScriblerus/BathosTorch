"""Sound search used by the API and by Agent 3 (corpus close-reader)."""

from __future__ import annotations

import heapq
import json
import re
from collections import Counter
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

import numpy as np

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

_GOLD_SOUND_LINES: Optional[dict[str, dict[str, Any]]] = None
_REPO_ROOT = Path(__file__).resolve().parents[1]


def _gold_line_key(text: str) -> str:
    cleaned = scriblerus_search.clean_display_text(str(text or ""))
    return " ".join(cleaned.split())


def gold_sound_line(text: str) -> Optional[dict[str, Any]]:
    """Desk Tape fields for a marked Sound line, when the live text matches gold."""
    global _GOLD_SOUND_LINES
    if _GOLD_SOUND_LINES is None:
        index: dict[str, dict[str, Any]] = {}
        candidates = []
        try:
            from training import round as train_round

            active = train_round.load_active_round() or {}
            for key in ("annotated_path", "raw_path"):
                raw = active.get(key)
                if raw:
                    candidates.append(Path(str(raw)))
        except Exception:
            pass
        candidates.extend(
            [
                _REPO_ROOT / "training" / "data" / "sound-corpus-7" / "annotated.jsonl",
                _REPO_ROOT / "training" / "out" / "sound-corpus-7" / "sound_corpus.jsonl",
                _REPO_ROOT / "sound_corpus.jsonl",
            ]
        )
        for path in candidates:
            if not path.exists():
                continue
            try:
                for line in path.read_text(encoding="utf-8").splitlines():
                    if not line.strip():
                        continue
                    row = json.loads(line)
                    if row.get("record_type") != "line":
                        continue
                    key = _gold_line_key(str(row.get("text") or ""))
                    if key and key not in index:
                        index[key] = dict(row)
            except Exception:
                index = {}
                continue
            if index:
                break
        _GOLD_SOUND_LINES = index
    key = _gold_line_key(text)
    row = _GOLD_SOUND_LINES.get(key)
    return dict(row) if row else None


def sound_line_side(
    text: str,
    row: Optional[Mapping[str, Any]] = None,
) -> dict[str, Any]:
    """Merge live row prosody with gold Tape fields used by Sound@k."""
    side: dict[str, Any] = {}
    gold = gold_sound_line(text)
    if gold:
        side.update(gold)
    if row is not None:
        getter = row.get if hasattr(row, "get") else None
        if getter:
            for key in (
                "id",
                "text",
                "meter",
                "stress_notation",
                "syllable_count",
                "feet",
                "contour",
                "phenomena",
            ):
                value = getter(key)
                if value not in (None, "", [], {}) and side.get(key) in (None, "", [], {}):
                    side[key] = value
    side["text"] = str(text or side.get("text") or "")
    return side


def sound_search_tier(req) -> str:
    """Two live Sound tiers.

    hop: Explore-from-line, or a Sense-card follow-up that asks for the
    2,500 shortlist. thorough: cold Sound Search scores every eligible line.
    """
    if bool(getattr(req, "from_line", False)) or explicit_seed_lines(req):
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

        active = train_round.load_active_round_cached()
        ranker = (active or {}).get("sound_ranker")
        if isinstance(ranker, Mapping) and ranker.get("weights"):
            return dict(ranker)
    except Exception:
        pass
    return None


def _resolve_sound_weights(req) -> tuple[Optional[dict[str, float]], Optional[str]]:
    """
    Prefer explicit req.sound_weights; else active training round; else defaults.

    Mix-bar weights stay off the hop path. Hop and cold both load the live
    ridge ranker from the active round.
    """
    override = getattr(req, "sound_weights", None)
    if isinstance(override, Mapping) and override:
        return prosody_analyzer.normalize_sound_weights(override), None
    from_line = bool(getattr(req, "from_line", False))
    if from_line:
        return None, None
    try:
        from training import round as train_round

        active = train_round.load_active_round_cached()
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

        active = train_round.load_active_round_cached()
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

        active = train_round.load_active_round_cached()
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


def verse_window_lines(text: str) -> list[str]:
    """Split a verse hop seed or candidate into scored lines."""
    return [ln.strip() for ln in str(text or "").splitlines() if ln.strip()]


def _line_rhyme_part(line: str) -> Optional[str]:
    analysis = prosody_analyzer.analyze_prosody(line)
    part = analysis.get("rhyme_part")
    return str(part) if part else None


def couplet_window_around(lines: Sequence[str], focus: str) -> list[str]:
    """Rhyme-period cell around the focus line. Triplets stay whole."""
    cleaned = [str(ln).strip() for ln in lines if str(ln).strip()]
    if len(cleaned) <= 1:
        return cleaned
    # A displayed Sense cell is already the reading unit. Keep a triplet or
    # short stanza instead of clipping it back to a heroic couplet.
    if 2 <= len(cleaned) <= 4:
        return cleaned
    focus_norm = " ".join(str(focus or "").split()).lower()
    idx = 0
    for i, line in enumerate(cleaned):
        if " ".join(line.split()).lower() == focus_norm or focus_norm in " ".join(line.split()).lower():
            idx = i
            break
    n = len(cleaned)
    if idx + 1 < n and scriblerus_search._verse_end_rhymes(cleaned[idx], cleaned[idx + 1]):
        return cleaned[idx : idx + 2]
    if idx > 0 and scriblerus_search._verse_end_rhymes(cleaned[idx - 1], cleaned[idx]):
        return cleaned[idx - 1 : idx + 1]
    start = max(0, idx - 1)
    end = min(n, start + 3)
    return cleaned[start:end]


def couplet_end_alignment_score(
    query_lines: Sequence[str],
    cand_lines: Sequence[str],
) -> float:
    """Mean end-rhyme across the best couplet alignment. One shared ending is not a window lock."""
    q_parts = [_line_rhyme_part(ln) for ln in query_lines]
    c_parts = [_line_rhyme_part(ln) for ln in cand_lines]
    if not q_parts or not c_parts:
        return 0.0
    best = 0.0
    for reverse in (False, True):
        c_seq = list(reversed(c_parts)) if reverse else list(c_parts)
        for offset in range(-len(c_seq) + 1, len(q_parts)):
            grades: list[float] = []
            for i, q_part in enumerate(q_parts):
                j = i + offset
                if 0 <= j < len(c_seq):
                    grades.append(float(prosody_analyzer.rhyme_grade(q_part, c_seq[j])))
                else:
                    grades.append(0.0)
            if grades:
                best = max(best, sum(grades) / len(grades))
    return float(best)


def window_mean_phonetic(
    query_lines: Sequence[str],
    cand_lines: Sequence[str],
    *,
    defer_inline: bool = False,
    sound_weights: Optional[Mapping[str, Any]] = None,
    rhyme_prior: Optional[Mapping[str, Any]] = None,
    sound_ranker: Optional[Mapping[str, Any]] = None,
    scansion_prior: Optional[Mapping[str, Any]] = None,
) -> tuple[float, str]:
    """Each query-window line must find a hearing in the candidate window."""
    if not query_lines or not cand_lines:
        return 0.0, ""
    scores: list[float] = []
    best_span = cand_lines[0]
    best_seen = -1.0
    for q_line in query_lines:
        analysis = prosody_analyzer.analyze_prosody(q_line, include_phoneme_sequence=True)
        query_side = sound_line_side(q_line)
        line_best = 0.0
        line_span = cand_lines[0]
        for c_line in cand_lines:
            cand_side = sound_line_side(c_line)
            phonetic, span = prosody_analyzer.windowed_phonetic_match(
                analysis,
                c_line,
                candidate_stress_notation=cand_side.get("stress_notation"),
                candidate_syllables=cand_side.get("syllable_count"),
                candidate_meter=cand_side.get("meter"),
                poetic=True,
                sound_weights=sound_weights,
                rhyme_prior=rhyme_prior,
                sound_ranker=sound_ranker,
                scansion_prior=scansion_prior,
                defer_inline=defer_inline,
                query_feet=query_side.get("feet"),
                candidate_feet=cand_side.get("feet"),
                query_line=query_side,
                candidate_line=cand_side,
            )
            if phonetic > line_best:
                line_best = float(phonetic)
                line_span = span or c_line
        scores.append(line_best)
        if line_best > best_seen:
            best_seen = line_best
            best_span = line_span
    return (sum(scores) / len(scores) if scores else 0.0), best_span


def window_mean_poetic(
    query_lines: Sequence[str],
    cand_lines: Sequence[str],
    *,
    scansion_prior: Optional[Mapping[str, Any]] = None,
    defer_inline: bool = True,
) -> float:
    if not query_lines or not cand_lines:
        return 0.0
    try:
        from training.sound_tape import poetic_similarity
    except Exception:
        return 0.0
    scores: list[float] = []
    for q_line in query_lines:
        best = 0.0
        for c_line in cand_lines:
            try:
                best = max(
                    best,
                    float(
                        poetic_similarity(
                            q_line,
                            c_line,
                            scansion_prior=scansion_prior,
                            defer_inline=defer_inline,
                        )
                    ),
                )
            except Exception:
                continue
        scores.append(best)
    return sum(scores) / len(scores) if scores else 0.0


def _hop_seed_line(seed: str, lines: Sequence[str]) -> str:
    """Prefer a searchable verse seed; skip ALL-CAPS titles / crumbs."""
    cand = str(seed or "").strip()
    if cand and scriblerus_search.is_searchable_sound_text(cand):
        return cand
    for line in lines:
        text = str(line or "").strip()
        if text and scriblerus_search.is_searchable_sound_text(text):
            return text
    return cand or (str(lines[0]).strip() if lines else "")


def explicit_seed_lines(req) -> list[str]:
    """Dragged card window, if the client sent one."""
    raw = getattr(req, "seed_lines", None)
    if raw is None or raw == "":
        return []
    if isinstance(raw, str):
        items = verse_window_lines(raw) or [raw.strip()]
    else:
        items = list(raw)
    out: list[str] = []
    for item in items:
        text = str(item or "").strip()
        if text:
            out.append(text)
    return out


# create_prosody_vector: syl, allit, stress16, meter5, vowel10, rhyme2, phones…
_PROSODY_RHYME_SLICE = slice(33, 35)


def pool_window_feature_vector(lines: Sequence[str]) -> np.ndarray:
    """Mean line prosody vector, with span end-rhyme / couplet endings kept."""
    cleaned = [str(ln).strip() for ln in lines if str(ln).strip()]
    if not cleaned:
        probe = prosody_analyzer.create_prosody_vector("", include_phoneme_sequence=True)
        return np.zeros_like(probe, dtype=np.float32)
    vecs = np.stack(
        [
            prosody_analyzer.create_prosody_vector(ln, include_phoneme_sequence=True)
            for ln in cleaned
        ]
    ).astype(np.float32)
    pooled = np.mean(vecs, axis=0)
    rhyme = _PROSODY_RHYME_SLICE
    if rhyme.stop <= pooled.shape[0]:
        # Keep the span's own endings instead of letting phone padding dilute them.
        pooled[rhyme] = np.mean(vecs[:, rhyme], axis=0)
        if len(cleaned) >= 2:
            pooled[rhyme] = 0.5 * (vecs[0, rhyme] + vecs[-1, rhyme])
    return pooled.astype(np.float32)


def pooled_window_matrix_scores(
    query_lines: Sequence[str],
    candidates: Sequence[Mapping[str, Any]],
) -> dict[tuple[Any, Any], float]:
    """One cosine pass: pooled query window vs each pooled candidate window."""
    if not query_lines or not candidates:
        return {}
    query_vec = pool_window_feature_vector(query_lines)
    q_norm = float(np.linalg.norm(query_vec)) + 1e-9
    query_unit = query_vec / q_norm
    rows: list[np.ndarray] = []
    keys: list[tuple[Any, Any]] = []
    for cand in candidates:
        window = verse_window_lines(
            str(cand.get("window_text") or cand.get("text") or "")
        ) or [str(cand.get("text") or "").strip()]
        rows.append(pool_window_feature_vector(window))
        keys.append((cand.get("table"), cand.get("id")))
    stacked = np.stack(rows)
    norms = np.linalg.norm(stacked, axis=1, keepdims=True) + 1e-9
    sims = (stacked / norms) @ query_unit
    return {key: float(sim) for key, sim in zip(keys, sims)}


def span_window_around(lines: Sequence[str], focus: str, span: int) -> list[str]:
    """Contiguous candidate window of length ``span`` around the focus line."""
    cleaned = [str(ln).strip() for ln in lines if str(ln).strip()]
    k = max(1, int(span or 1))
    if not cleaned:
        seed = str(focus or "").strip()
        return [seed] if seed else []
    focus_norm = " ".join(str(focus or "").split()).lower()
    idx = 0
    for i, line in enumerate(cleaned):
        folded = " ".join(line.split()).lower()
        if folded == focus_norm or (focus_norm and focus_norm in folded):
            idx = i
            break
    if k <= 1:
        return [cleaned[idx]]
    if len(cleaned) <= k:
        return cleaned
    start = idx
    if start + k > len(cleaned):
        start = max(0, len(cleaned) - k)
    return cleaned[start : start + k]


def resolve_hop_window(db, req) -> list[str]:
    """Couplet window for a verse hop. A single displayed line grows to its pair.

    Displayed Sense cells of 2–4 lines stay the hop unit (couplet / triplet).
    Longer multi-couplet cards clip around ``seed_line`` so a 5-line passage
    does not dilute couplet scoring into an empty desk.

    An explicit ``seed_lines`` window skips that silent seed and clip.
    """
    explicit = explicit_seed_lines(req)
    if explicit:
        return explicit
    lines = verse_window_lines(getattr(req, "query", "") or "")
    seed = _hop_seed_line(
        str(getattr(req, "seed_line", None) or "").strip(),
        lines,
    )
    if not seed:
        seed = lines[0] if lines else str(getattr(req, "query", "") or "").strip()
    if 2 <= len(lines) <= 4:
        return [ln for ln in lines if ln]
    if len(lines) > 4:
        clipped = couplet_window_around(lines, seed)
        if len(clipped) >= 2:
            return clipped
        if clipped:
            seed = clipped[0]
    table = getattr(req, "exclude_table", None)
    row_id = getattr(req, "exclude_id", None)
    source = getattr(req, "exclude_source", None)
    category = None
    if table in {"poem_nodes", "play_nodes"} and row_id is not None:
        expanded = _neighbor_window(db, str(table), int(row_id), seed)
        if expanded:
            return expanded
    found = _lookup_verse_row(db, seed, source=source)
    if found:
        table, row_id, source, category = found
        expanded = _neighbor_window(db, table, row_id, seed)
        if expanded:
            return expanded
    return [seed] if seed else lines


def _sound_hit_norm_lines(row: Mapping[str, Any]) -> list[str]:
    raw = str(
        row.get("full_text") or row.get("text") or row.get("match_text") or ""
    )
    out: list[str] = []
    seen: set[str] = set()
    for line in verse_window_lines(raw) or [raw.strip()]:
        key = scriblerus_search.normalize_for_dedupe(line)
        # Short crumbs ("O,", "and") must not collapse unrelated couplets.
        if len(key) < 16 or key in seen:
            continue
        seen.add(key)
        out.append(key)
    return out


def sound_hits_line_overlap(
    a: Mapping[str, Any],
    b: Mapping[str, Any],
    *,
    frac: float = 0.5,
) -> bool:
    """True when two hop hits share a verse line or >``frac`` of their lines."""
    la = _sound_hit_norm_lines(a)
    lb = _sound_hit_norm_lines(b)
    if not la or not lb:
        return False
    sa, sb = set(la), set(lb)
    shared = sa & sb
    if shared:
        return True
    denom = min(len(sa), len(sb))
    return denom > 0 and (len(shared) / denom) > frac


def dedupe_sound_hop_line_overlap(
    results: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Keep higher-scoring hop hits; drop later adjacent/overlapping windows."""
    ranked = sorted(
        (dict(r) for r in results),
        key=lambda x: float(x.get("similarity") or x.get("phonetic") or 0),
        reverse=True,
    )
    kept: list[dict[str, Any]] = []
    for row in ranked:
        if any(sound_hits_line_overlap(row, prev) for prev in kept):
            continue
        kept.append(row)
    return kept


def _lookup_verse_row(db, seed: str, *, source: Optional[str] = None):
    text = str(seed or "").strip()
    if not text:
        return None
    for table, field in (("poem_nodes", "line"), ("play_nodes", "line")):
        filters = [f"{field} = :seed"]
        params: dict[str, Any] = {"seed": text}
        if source:
            filters.append("source = :source")
            params["source"] = source
        sql = f"""
            SELECT id, source, category
            FROM {table}
            WHERE {' AND '.join(filters)}
            ORDER BY id
            LIMIT 1
        """
        try:
            row = db.execute(sql_text(sql), params).fetchone()
        except Exception:
            row = None
        if row:
            mapping = row._mapping
            return table, int(mapping["id"]), mapping.get("source"), mapping.get("category")
    return None


def _neighbor_window(db, table: str, row_id: int, seed: str) -> list[str]:
    field = scriblerus_search.TABLE_TEXT_FIELDS.get(table)
    if not field:
        return []
    sql = f"""
        SELECT id, source, category, {field} AS text
        FROM {table}
        WHERE id BETWEEN :lo AND :hi
        ORDER BY id
    """
    try:
        rows = db.execute(sql_text(sql), {"lo": int(row_id) - 1, "hi": int(row_id) + 1}).fetchall()
    except Exception:
        return []
    seed_row = None
    ordered: list[tuple[int, str, str, str]] = []
    for row in rows:
        mapping = row._mapping
        line = scriblerus_search.clean_display_text(str(mapping.get("text") or "")).strip()
        if not line:
            continue
        ordered.append(
            (
                int(mapping["id"]),
                str(mapping.get("source") or ""),
                str(mapping.get("category") or ""),
                line,
            )
        )
        if int(mapping["id"]) == int(row_id):
            seed_row = ordered[-1]
    if not seed_row:
        return couplet_window_around([seed] if seed else [], seed)
    neighborhood = [
        line
        for rid, source, category, line in ordered
        if source == seed_row[1] and category == seed_row[2]
    ]
    focus = seed or seed_row[3]
    return couplet_window_around(neighborhood or [focus], focus)


def hop_window_near_self(hop_window: str, candidate: str) -> bool:
    """Drop the seed cell and any neighbor that reprints one of its lines."""
    if _sound_near_self(hop_window, candidate):
        return True
    hop_lines = verse_window_lines(hop_window)
    cand_lines = verse_window_lines(candidate) or [str(candidate or "").strip()]
    for hop_line in hop_lines:
        for cand_line in cand_lines:
            if hop_line and cand_line and _sound_near_self(hop_line, cand_line):
                return True
    return False


def attach_couplet_windows(db, rows: Sequence[dict[str, Any]]) -> None:
    """Give each shortlisted verse candidate its couplet window before hop scoring."""
    by_table: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        table = str(row.get("table") or "")
        if table in {"poem_nodes", "play_nodes"} and row.get("id") is not None:
            by_table.setdefault(table, []).append(row)
        else:
            row["window_text"] = str(row.get("text") or "")
    for table, group in by_table.items():
        field = scriblerus_search.TABLE_TEXT_FIELDS.get(table)
        ids = sorted({int(r["id"]) for r in group})
        if not field or not ids:
            continue
        neighbor_ids = sorted({i + delta for i in ids for delta in (-1, 0, 1)})
        sql = f"""
            SELECT id, source, category, {field} AS text
            FROM {table}
            WHERE id = ANY(:ids)
        """
        try:
            fetched = db.execute(sql_text(sql), {"ids": neighbor_ids}).fetchall()
        except Exception:
            fetched = []
        by_id = {}
        for item in fetched:
            mapping = item._mapping
            by_id[int(mapping["id"])] = mapping
        for row in group:
            rid = int(row["id"])
            seed_map = by_id.get(rid)
            seed_line = scriblerus_search.clean_display_text(
                str((seed_map or {}).get("text") or row.get("text") or "")
            ).strip()
            neighborhood = [seed_line] if seed_line else []
            source = str((seed_map or row).get("source") or "")
            category = str((seed_map or row).get("category") or "")
            for nid in (rid - 1, rid + 1):
                neighbor = by_id.get(nid)
                if not neighbor:
                    continue
                if str(neighbor.get("source") or "") != source:
                    continue
                if str(neighbor.get("category") or "") != category:
                    continue
                line = scriblerus_search.clean_display_text(
                    str(neighbor.get("text") or "")
                ).strip()
                if not line:
                    continue
                if nid < rid:
                    neighborhood = [line, *neighborhood]
                else:
                    neighborhood = [*neighborhood, line]
            window = couplet_window_around(neighborhood or [seed_line], seed_line)
            if seed_map is not None:
                try:
                    period, _scheme = scriblerus_search.rhyme_unit_for_work(
                        db,
                        table,
                        str(seed_map.get("source") or ""),
                        seed_map.get("category"),
                    )
                except Exception:
                    period = 2
                if int(period or 2) >= 3 and len(neighborhood) >= 3:
                    window = neighborhood[:3]
            row["window_text"] = "\n".join(window) if window else seed_line


def attach_span_windows(db, rows: Sequence[dict[str, Any]], span: int) -> None:
    """Give each shortlisted verse candidate a window of matching hop span k."""
    k = max(1, int(span or 1))
    by_table: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        table = str(row.get("table") or "")
        if table in {"poem_nodes", "play_nodes"} and row.get("id") is not None:
            by_table.setdefault(table, []).append(row)
        else:
            row["window_text"] = str(row.get("text") or "")
    radius = max(0, k - 1)
    for table, group in by_table.items():
        field = scriblerus_search.TABLE_TEXT_FIELDS.get(table)
        ids = sorted({int(r["id"]) for r in group})
        if not field or not ids:
            continue
        neighbor_ids = sorted(
            {i + delta for i in ids for delta in range(-radius, radius + 1)}
        )
        sql = f"""
            SELECT id, source, category, {field} AS text
            FROM {table}
            WHERE id = ANY(:ids)
        """
        try:
            fetched = db.execute(sql_text(sql), {"ids": neighbor_ids}).fetchall()
        except Exception:
            fetched = []
        by_id = {}
        for item in fetched:
            mapping = item._mapping
            by_id[int(mapping["id"])] = mapping
        for row in group:
            rid = int(row["id"])
            seed_map = by_id.get(rid)
            seed_line = scriblerus_search.clean_display_text(
                str((seed_map or {}).get("text") or row.get("text") or "")
            ).strip()
            source = str((seed_map or row).get("source") or "")
            category = str((seed_map or row).get("category") or "")
            left: list[str] = []
            right: list[str] = []
            for delta in range(1, radius + 1):
                for nid, bucket in ((rid - delta, left), (rid + delta, right)):
                    neighbor = by_id.get(nid)
                    if not neighbor:
                        continue
                    if str(neighbor.get("source") or "") != source:
                        continue
                    if str(neighbor.get("category") or "") != category:
                        continue
                    line = scriblerus_search.clean_display_text(
                        str(neighbor.get("text") or "")
                    ).strip()
                    if not line:
                        continue
                    if nid < rid:
                        bucket.insert(0, line)
                    else:
                        bucket.append(line)
            neighborhood = [*left, *([seed_line] if seed_line else []), *right]
            window = span_window_around(neighborhood or [seed_line], seed_line, k)
            row["window_text"] = "\n".join(window) if window else seed_line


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

    explicit_seeds = explicit_seed_lines(req)
    from_line = bool(getattr(req, "from_line", False)) or bool(explicit_seeds)
    search_tier = sound_search_tier(req)
    thorough = search_tier == "thorough"
    hop_window_lines = resolve_hop_window(db, req) if from_line else []
    hop_window = "\n".join(hop_window_lines) if hop_window_lines else str(req.query or "")
    hop_uses_couplet = from_line and len(hop_window_lines) >= 2
    hop_uses_explicit_span = bool(explicit_seeds)
    # Near-self / unit analysis must hear the hop cell, not a 5-line Sense card.
    hop_query = hop_window if from_line and hop_window else str(req.query or "")
    query_units = (
        hop_window_lines
        if hop_uses_couplet
        else (
            hop_window_lines
            if from_line and hop_window_lines
            else (scriblerus_search.sound_query_units(req.query) or [req.query])
        )
    )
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
    if sound_ranker is not None and not weights_round_id:
        try:
            from training import round as train_round

            active = train_round.load_active_round_cached() or {}
            weights_round_id = str(active.get("round_id") or "") or None
        except Exception:
            weights_round_id = None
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
    pooled_scores: dict[tuple[Any, Any], float] = {}

    def _score_candidate(text_content, row_map, table_name):
        stress = row_map.get('stress_notation') if hasattr(row_map, 'get') else row_map['stress_notation']
        syllables = row_map.get('syllable_count') if hasattr(row_map, 'get') else row_map['syllable_count']
        meter = row_map.get('meter') if hasattr(row_map, 'get') else row_map['meter']
        phonetics = []
        match_span = text_content
        best_ph = -1.0
        cand_window_lines = verse_window_lines(
            str(row_map.get("window_text") or text_content)
            if hasattr(row_map, "get")
            else text_content
        ) or [text_content]
        if hop_uses_couplet:
            phonetic, match_span = window_mean_phonetic(
                hop_window_lines,
                cand_window_lines,
                # Same full ridge score as Cold Search and Sound@k.
                defer_inline=False,
                sound_weights=sound_weights,
                rhyme_prior=rhyme_prior,
                sound_ranker=sound_ranker,
                scansion_prior=scansion_prior,
            )
            # window_mean_phonetic already hears rhyme, phones, and meter on
            # every line of the cell. Do not add a second end-rhyme vote.
            if hop_uses_explicit_span:
                pooled = pooled_scores.get(
                    (
                        table_name,
                        row_map.get("id") if hasattr(row_map, "get") else None,
                    )
                )
                if pooled is not None:
                    # Keep the calibrated ridge score; let the pooled span vote lightly.
                    phonetic = min(
                        1.0,
                        float(phonetic)
                        * (0.92 + 0.08 * max(0.0, min(1.0, float(pooled)))),
                    )
        else:
            query_text = str(
                (hop_window_lines[0] if hop_window_lines else req.query) or text_content
            )
            query_side = sound_line_side(query_text)
            cand_side = sound_line_side(text_content, row_map)
            for analysis in unit_analyses:
                phonetic, span = prosody_analyzer.windowed_phonetic_match(
                    analysis,
                    text_content,
                    candidate_stress_notation=stress or cand_side.get("stress_notation"),
                    candidate_syllables=syllables or cand_side.get("syllable_count"),
                    candidate_meter=meter or cand_side.get("meter"),
                    allow_windows=allow_windows,
                    poetic=from_line,
                    sound_weights=sound_weights,
                    rhyme_prior=rhyme_prior,
                    sound_ranker=sound_ranker,
                    scansion_prior=scansion_prior,
                    # Hop uses the same full ridge score as Cold Search / Sound@k.
                    defer_inline=False,
                    query_feet=query_side.get("feet"),
                    candidate_feet=cand_side.get("feet"),
                    query_line=query_side,
                    candidate_line=cand_side,
                )
                phonetics.append(phonetic)
                if phonetic > best_ph:
                    best_ph = phonetic
                    match_span = span
            # A pasted couplet is two lines. Keep the line that matches.
            # Averaging in the other line ("priest" against a "pest" neighbor)
            # drags a real hit under the floor.
            phonetic = max(phonetics) if phonetics else 0.0
            if hop_uses_explicit_span:
                pooled = pooled_scores.get(
                    (
                        table_name,
                        row_map.get("id") if hasattr(row_map, "get") else None,
                    )
                )
                if pooled is not None:
                    phonetic = min(
                        1.0,
                        float(phonetic)
                        * (0.92 + 0.08 * max(0.0, min(1.0, float(pooled)))),
                    )
        lexical = scriblerus_search.lexical_match_score(req.query, text_content)
        name_echo = prosody_analyzer.name_echo_score(req.query, text_content)
        poetic = 0.0
        if from_line:
            if hop_uses_couplet:
                poetic = window_mean_poetic(
                    hop_window_lines,
                    cand_window_lines,
                    scansion_prior=scansion_prior,
                    defer_inline=True,
                )
            else:
                try:
                    from training.sound_tape import poetic_similarity

                    poetic = float(
                        poetic_similarity(
                            hop_query,
                            text_content,
                            scansion_prior=scansion_prior,
                            meter=str(meter or "iambic"),
                            defer_inline=True,
                        )
                    )
                except Exception:
                    poetic = 0.0
        if from_line:
            # Rank hops with the same ridge phonetic score Sound@k measures.
            # The couplet/triplet window is the only hop-only scope.
            score = phonetic
        else:
            score = scriblerus_search.blend_sound_score(phonetic, lexical, name_echo)
        bump = 0.0
        for analysis in unit_analyses:
            bump = max(bump, prosody_analyzer.sound_match_bump(analysis, text_content))
        # Sound@k ranks the ridge phonetic score. Keep bump only as a live
        # admission hint when no ranker is loaded.
        if sound_ranker is None:
            score = min(1.0, float(score) + bump)
        return score, phonetic, lexical, name_echo, match_span, poetic, bump

    collection_floor = 0.32 if from_line else (0.36 if cascade_query else 0.40)
    display_floor = 0.42 if from_line else (0.50 if cascade_query else 0.55)

    def _clears_floor(phonetic, lexical, name_echo, bump) -> bool:
        # Explore no longer treats a common ending as half the score, so the
        # old 0.52 floor was sitting on top of that inflation.
        # Collection admits the lower band; display_floor still decides the desk.
        if phonetic >= collection_floor or prosody_analyzer.bump_keeps_candidate(bump):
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
        if _sound_near_self(hop_query, text_content, query_analysis=query_analysis):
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
            "_collection_admit": bool(
                phonetic < display_floor
                and phonetic >= collection_floor
                and (lexical or 0) < 0.5
                and (name_echo or 0) < 0.55
            ),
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
                if _sound_near_self(hop_query, text_content, query_analysis=query_analysis):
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
                    hop_query, combined, query_analysis=query_analysis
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
    pooled_scores: dict[tuple[Any, Any], float] = {}
    if hop_uses_explicit_span:
        attach_span_windows(db, to_score, len(hop_window_lines) or 1)
        to_score = [
            cand
            for cand in to_score
            if not hop_window_near_self(
                hop_window, str(cand.get("window_text") or cand.get("text") or "")
            )
        ]
        pooled_scores = pooled_window_matrix_scores(hop_window_lines, to_score)
    elif hop_uses_couplet:
        attach_couplet_windows(db, to_score)
        to_score = [
            cand
            for cand in to_score
            if not hop_window_near_self(
                hop_window, str(cand.get("window_text") or cand.get("text") or "")
            )
        ]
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
    phonetic_floor = display_floor
    if from_line:
        scored_results = [
            r for r in scored_results
            if (
                (r.get("_phonetic") or 0) >= collection_floor
                or prosody_analyzer.bump_keeps_candidate(r.get("_bump") or 0)
            )
            and (r.get("table"), r.get("id")) != exclude_key
            and not _sound_near_self(
                hop_query, r.get("text") or "", query_analysis=query_analysis
            )
        ]
        # Ridge already hears consonance and the other live channels.
        # Pass B stays only when no live ranker is loaded.
        if sound_ranker is None:
            try:
                from training.sound_passes import apply_inline_pass_b

                scored_results = apply_inline_pass_b(
                    scored_results, hop_window if hop_uses_couplet else hop_query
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
                min_phonetic=collection_floor,
            )
            or (
                prosody_analyzer.bump_keeps_candidate(r.get("_bump") or 0)
                and not (named_query and has_name_hits)
            )
        ]
    ranked = scriblerus_search.rank_by_relation(scored_results, relation, candidate_pool)
    for r in ranked:
        if not r.get("_collection_admit"):
            continue
        ph = float(r.get("_phonetic") or 0)
        shortfall = max(0.0, display_floor - ph)
        if shortfall:
            r["similarity"] = float(r.get("similarity") or 0) - shortfall
    ranked = [
        r for r in ranked
        if (
            float(r.get("_phonetic") or 0) >= display_floor
            or float(r.get("similarity") or 0) >= display_floor
            or float(r.get("_lexical") or 0) >= 0.5
            or float(r.get("_name_echo") or 0) >= 0.55
        )
    ]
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
                    text=str(
                        (hop_window_lines[0] if hop_window_lines else req.query) or ""
                    ),
                    meter="iambic",
                    scansion_prior=scansion_prior,
                )
                cand_t = line_tape(
                    text=str(r.get("match_text") or r.get("text") or "").split("\n")[0],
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
        db, clustered[:pool_n], query=hop_query if from_line else req.query
    )
    if from_line:
        final_results = scriblerus_search.dedupe_results(final_results)
        # Enrich expands each line to a rhyme round, so adjacent corpus ids
        # reprint the same couplet line as two top hits. Collapse those.
        final_results = dedupe_sound_hop_line_overlap(final_results)
        if hop_uses_couplet or hop_uses_explicit_span:
            final_results = [
                r
                for r in final_results
                if not hop_window_near_self(
                    hop_window,
                    str(r.get("full_text") or r.get("text") or ""),
                )
            ]
        final_results.sort(
            key=lambda x: float(x.get("similarity") or x.get("phonetic") or 0),
            reverse=True,
        )
        final_results = final_results[:take]
    for i, r in enumerate(final_results, start=1):
        r["rank"] = i
        r["sound_score"] = round(float(r.get("similarity") or 0), 4)
    
    return {
        "query": hop_window if from_line and hop_window else req.query,
        "seed_line": (
            (explicit_seeds[0] if explicit_seeds else "")
            or str(getattr(req, "seed_line", None) or "").strip()
            or (hop_window_lines[0] if hop_window_lines else str(req.query or ""))
        ),
        "hop_window": hop_window_lines if from_line else None,
        "used_seed_lines": (
            list(hop_window_lines)
            if from_line and hop_window_lines
            else (verse_window_lines(str(req.query or "")) or [str(req.query or "")])
        ),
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
        "ranked_by": (
            "sound_score_pass_b"
            if from_line and sound_ranker is None
            else "sound_score"
        ),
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
            if from_line and sound_ranker is None
            else None
        ),
        "sound_weights": (
            weights_display
            if sound_weights is not None
            else (
                {
                    k: int(round(100 * v))
                    for k, v in prosody_analyzer.normalize_sound_weights(
                        (sound_ranker or {}).get("display_weights")
                    ).items()
                }
                if sound_ranker is not None
                and isinstance((sound_ranker or {}).get("display_weights"), Mapping)
                else None
            )
        ),
        "sound_weights_round_id": weights_round_id,
        "sound_ranker_fit": (
            str(sound_ranker.get("fit") or "") or None if sound_ranker else None
        ),
        "sound_weights_source": (
            "request" if getattr(req, "sound_ranker", None) or getattr(req, "sound_weights", None) else (
                "active_round" if sound_ranker is not None or weights_round_id else (
                    "legacy_poetic" if from_line else "defaults"
                )
            )
        ),
    }
