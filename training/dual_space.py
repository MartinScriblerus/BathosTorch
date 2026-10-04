"""
Dual architecture: MiniLM (Sense) × CMU/prosody (Sound)

==========================================================================
THESIS (Pope) — product north star
==========================================================================

  "The Sound must seem an Echo to the Sense."
      — An Essay on Criticism

Over a multi-author archive (verse, prose, letters, paratext), any token,
line, or Ask opens a *fan of senses*. For each sense-bearing hit, Sound
may:

  · echo that sense          → hop fits (Sound seems an Echo to the Sense)
  · fail to echo             → interesting failed hop / skilled irony /
                               ornamental cadence without semantic kinship
  · bridge to another sense  → parallelism:
        Sense A ──sound──► Z ──sense──► Sense B
        (A → Z || Z → B)

The UI + AI dual is built to *mark* these cases and let a researcher hop
across the archive — not to collapse Sense and Sound into one vector.

==========================================================================
TWO ENGINES (keep separate)
==========================================================================

  Sense  MiniLM cosine over Postgres embeddings
  Sound  CMUdict + prosody_analyzer (+ ScansionDesk gold; optional audio soft)

Fusing embeddings early erases the literary distinction the thesis needs.
Compose with named operators; attribute every hop.

==========================================================================
OPERATORS / HOP TYPES
==========================================================================

  sense_retrieve(M, axis)     fan-out of senses for motif M
                              axis ∈ {similar, opposite, orthogonal}
  sound_fanout(L, feature)    phonetic neighbors of line L
  echo_fit(L, N, M)           does Sound-neighbor N still echo Sense of
                              seed L / motif M?  → verdict below
  irony_mark                  strong Sound, weak Sense re-entry
  failed_hop                  Sound path that does not re-enter Sense
  parallel_bridge(A, Z, B)    Sense A → Sound Z → Sense B
  aside_unfollowed            Sense opened, graph dropped — fork bait
  hud_motif                   Ollama suggestions only (no gold labels)

Verdicts for a Sound neighbor N of Sense-seed L under Ask/motif M:

  echo_fit       Sound(N≈L) and Sense(N≈L or N≈M) — Sound seems echo
  ironic_sound   Sound(N≈L) but Sense(N distant from L and M) —
                 skilled dissonance / parody cadence / empty chiming
  orphan_sound   weak Sound after all (noise)
  bridge_out     Sound(N≈L) and Sense(N≈M₂≠M) — opens Sense B
                 (parallelism candidate: record Z=N, A=L's sense, B=M₂)

==========================================================================
UI DUAL (researcher-facing)
==========================================================================

  Live Ask desk     Sense path + Not-followed asides + motif HUD
  Card · Echo lens  after Explore sound: tag each hop (fit / irony /
                    bridge) — fan-out that draws the eye to interesting
                    and failed hops
  Train             gold Sound (JSONL) + optional Sense pairs; prefs
                    expose axes; never LLM-label gold

Archive genres (poetry / prose / letters / paratext) remain scope filters;
the echo thesis applies across them — a letter that *sounds* like a couplet
while *sensing* elsewhere is exactly an irony/bridge event.

==========================================================================
AI DUAL (what learns what)
==========================================================================

  Sense teacher     human Ask↔line pairs → MiniLM / axis ranking
  Sound teacher     ScansionDesk links → CMU feature weights
  Path teacher      later: which hop sequences researchers Follow —
                    ranks paths (fit vs irony vs bridge), does not fuse
                    MiniLM+CMU into one embedder

See training/pipeline.py for pair build; echo_lens() scores hops at runtime.
"""

from __future__ import annotations

import re
from typing import Any, Literal

SenseAxis = Literal["similar", "opposite", "orthogonal"]
SoundFeature = Literal["rhyme", "internal_rhyme", "partial_phone", "meter", "audio_soft"]
# Orthogonal Echo hop: strong Sound, Sense not near Ask (and not clearly contrary).
HopVerdict = Literal[
    "echo_similar",       # S1 — Sound re-enters similar Sense
    "echo_contrary",      # S2 — Sound with contrary Sense (low cosine to Ask)
    "echo_contradictory", # ~S1 — Sound without Sense re-entry (mid/unclear Ask cosine)
    "ironic_sound",       # strong Sound, no clean Sense axis
    "orphan_sound",       # weak phonetic neighbor
    "bridge_out",
]

OPERATORS: dict[str, dict[str, Any]] = {
    "sense_retrieve": {
        "space": "sense",
        "engine": "minilm",
        "ui": "Ask / Start Research",
        "thesis": "fan-out of senses for the Ask (similar · contrary · orthogonal)",
    },
    "sound_fanout": {
        "space": "sound",
        "engine": "cmu_prosody",
        "ui": "Explore sound",
        "thesis": "fan-out of phonetic kin — then Echo lens tags each hop",
    },
    "echo_similar": {
        "space": "joint",
        "engine": "compose",
        "ui": "Echo lens · S1",
        "thesis": "Strong Sound and Sense near the Ask (similar)",
    },
    "echo_contrary": {
        "space": "joint",
        "engine": "compose",
        "ui": "Echo lens · S2 contrary",
        "thesis": "Strong Sound and Sense far from the Ask (contrary band)",
    },
    "echo_contradictory": {
        "space": "joint",
        "engine": "compose",
        "ui": "Echo lens · non-echo",
        "thesis": (
            "Strong Sound but Sense-to-Ask is middling — phonetic neighbor "
            "without clear re-entry to the Ask motif (not “bad verse”)."
        ),
    },
    "ironic_sound": {
        "space": "joint",
        "engine": "compose",
        "ui": "Echo lens tag",
        "thesis": "Strong Sound without a clean Sense axis — keep marked",
    },
    "parallel_bridge": {
        "space": "joint",
        "engine": "compose",
        "ui": "Echo lens · bridge",
        "thesis": "Sense A → Sound Z → Sense B (A→Z || Z→B)",
    },
    "aside_unfollowed": {
        "space": "sense",
        "engine": "graph_reject",
        "ui": "Not-followed feed",
        "thesis": "senses opened then dropped — pathfinding forks",
    },
    "hud_motif": {
        "space": "sense",
        "engine": "ollama_optional",
        "ui": "Nearby motifs HUD",
        "thesis": "suggest next Sense queries; never write gold labels",
    },
}

# Cosine thresholds for Echo lens (tunable; local MiniLM scale).
# Mid Sense-to-Ask + strong Sound → non-echo (orthogonal band).
S1_SIMILAR_MIN = 0.38          # N near Ask motif → similar echo
S2_CONTRARY_MAX = 0.14         # N far from Ask → contrary echo candidate
CONTRADICTORY_LO = 0.14        # band between contrary and similar
CONTRADICTORY_HI = 0.38
IRONIC_SOUND_MIN = 0.50
ORPHAN_SOUND_MAX = 0.42
SEED_KIN_MIN = 0.40            # still near Sense seed line even if Ask drifts


def classify_hop(
    *,
    sense_to_seed: float,
    sense_to_ask: float,
    sound_score: float | None = None,
) -> HopVerdict:
    """
    Attribute a Sound neighbor relative to Ask motif M via MiniLM cosines.

    non-echo (`echo_contradictory`): strong Sound + middling Sense-to-Ask —
    a phonetic neighbor that does not clearly re-enter the Ask. Not a quality
    judgment on the line.
    """
    sound = 1.0 if sound_score is None else float(sound_score)
    s_ask = float(sense_to_ask)
    s_seed = float(sense_to_seed)

    if sound < ORPHAN_SOUND_MAX and s_ask < S1_SIMILAR_MIN and s_seed < SEED_KIN_MIN:
        return "orphan_sound"

    # S1 — similar: Sound hop still lives in the Ask's sense
    if s_ask >= S1_SIMILAR_MIN or (s_seed >= SEED_KIN_MIN and s_ask >= CONTRADICTORY_LO):
        return "echo_similar"

    # S2 — contrary: Sound hop sits at the far end from M
    if s_ask <= S2_CONTRARY_MAX and sound >= IRONIC_SOUND_MIN:
        return "echo_contrary"

    # ~S1 — non-echo: neither clearly similar nor contrary, but Sound is strong
    if CONTRADICTORY_LO < s_ask < CONTRADICTORY_HI and sound >= IRONIC_SOUND_MIN:
        return "echo_contradictory"
    if sound >= IRONIC_SOUND_MIN and s_ask < S1_SIMILAR_MIN:
        return "echo_contradictory"

    if sound >= IRONIC_SOUND_MIN or sound_score is None:
        return "ironic_sound"
    return "orphan_sound"


def hop_label(verdict: HopVerdict) -> str:
    return {
        "echo_similar": "Same idea — also sounds alike",
        "echo_contrary": "Opposite idea — still sounds alike",
        "echo_contradictory": "Sounds alike — idea is neither near nor opposite",
        "ironic_sound": "Sounds alike — meaning unclear vs Ask",
        "orphan_sound": "Weak sound match",
        "bridge_out": "Sound opens another idea",
    }[verdict]


def hop_axis(verdict: HopVerdict) -> SenseAxis | None:
    return {
        "echo_similar": "similar",
        "echo_contrary": "opposite",
        "echo_contradictory": "orthogonal",
        "ironic_sound": "orthogonal",
        "orphan_sound": None,
        "bridge_out": None,
    }.get(verdict)


def hop_parallelism(verdict: HopVerdict) -> str | None:
    """Internal path notation — do not surface in Research UI."""
    return {
        "echo_similar": "Sense(seed) → Sound(Z) || Sound(Z) → Sense(ask·similar)",
        "echo_contrary": "Sense(seed) → Sound(Z) || Sound(Z) → Sense(ask·contrary)",
        "echo_contradictory": (
            "Sense(seed) → Sound(Z) ⟂ Sense(ask) — non-echo (mid Ask cosine)"
        ),
        "ironic_sound": "Sense(seed) → Sound(Z) ⟂ Sense(ask) — no clean axis",
        "orphan_sound": None,
        "bridge_out": "Sense A → Sound Z → Sense B (A→Z || Z→B)",
    }.get(verdict)


def cross_mode_label(sense_axis: SenseAxis, sound_feature: SoundFeature) -> str:
    s = {
        "similar": "S1 similar",
        "opposite": "S2 contrary",
        "orthogonal": "~S1 orthogonal / non-echo",
    }[sense_axis]
    p = {
        "rhyme": "rhyme/echo",
        "internal_rhyme": "internal rhyme",
        "partial_phone": "assonance/consonance",
        "meter": "unique rhythm",
        "audio_soft": "audio soft",
    }[sound_feature]
    return f"{s} × {p}"


def should_fuse_embeddings() -> bool:
    return False


def path_opportunity_notes() -> list[str]:
    return [
        "Fan Sense(M) on similar · contrary · orthogonal; keep non-echo Sound hops visible.",
        "From Sense hit L, fan Sound(L); Echo lens tags S1 / S2 / non-echo hops.",
        "Non-echo: strong Sound + middling Sense-to-Ask (not a verse-quality label).",
        "Contrary echo: cadence kinship with low Sense-to-Ask.",
        "Parallelism: Sense A → Sound Z → Sense B (log both legs).",
        "Never fuse MiniLM+CMU; teach path ranking from which hops researchers Follow.",
        "Comparative specialty: cross-author *and* intra-author work pairs "
        "(Pope A ≷ Pope B) — separate head from prosody generalist.",
        "Plain search path: Ask with default similar — no Train/Echo required.",
    ]


def score_sound_sense_bridges(
    *,
    ask: str,
    hits: list[dict[str, Any]],
    relation: str = "orthogonal",
    sound_min: float = 0.42,
    sense_max: float | None = None,
) -> dict[str, Any]:
    """
    Orthogonal / contrary Ask hits where Sound still locks to the motif.

    Use case: writer treats thing and not-thing in nearly the same cadence —
    strong Sound + orthogonal (or contrary) Sense → possible hidden kinship,
    irony, or parody. Sense floor is low (orthogonal ≈ mid/near-zero cosine;
    contrary ≈ low cosine); Sound must clear `sound_min`.
    """
    import ml
    import torch.nn.functional as F
    import prosody_analyzer

    motif = (ask or "").strip()
    rel = (relation or "orthogonal").lower()
    if sense_max is None:
        sense_max = (
            S1_SIMILAR_MIN - 0.02
            if rel == "orthogonal"
            else (S2_CONTRARY_MAX + 0.08 if rel in {"opposite", "contrary"} else S1_SIMILAR_MIN)
        )

    rows: list[dict[str, Any]] = []
    texts = [motif or " "]
    for h in hits:
        t = str(h.get("match_text") or h.get("text") or h.get("full_text") or "").strip()
        if not t or not motif:
            continue
        rows.append({**h, "_bridge_text": t})
        texts.append(t)
    if not rows:
        return {
            "ask": ask,
            "relation": rel,
            "bridges": [],
            "note": "No hits to bridge.",
            "thesis": (
                "Lines that sound like your Ask even when their meaning sits aside."
            ),
        }

    q_pros = prosody_analyzer.analyze_prosody(motif, include_phoneme_sequence=True)
    try:
        from training import round as train_round

        active = train_round.load_active_round()
        sound_weights = (active or {}).get("sound_weights")
        sound_ranker = (active or {}).get("sound_ranker")
        if not isinstance(sound_ranker, dict) or not sound_ranker.get("weights"):
            sound_ranker = None
    except Exception:
        sound_weights = None
        sound_ranker = None
    vecs = ml.embed(texts).detach().cpu()
    if vecs.ndim == 1:
        vecs = vecs.unsqueeze(0)
    ask_v = vecs[0]
    bridges: list[dict[str, Any]] = []
    for i, h in enumerate(rows):
        t = h["_bridge_text"]
        sense = float(F.cosine_similarity(ask_v.unsqueeze(0), vecs[1 + i].unsqueeze(0)).item())
        sound = float(
            prosody_analyzer.phonetic_similarity(
                q_pros,
                t,
                poetic=True,
                sound_weights=sound_weights,
                sound_ranker=sound_ranker,
            )
        )
        if sound < sound_min:
            continue
        if rel in {"orthogonal", "opposite", "contrary"} and sense > sense_max:
            # Too Sense-similar for this axis — not a shadow bridge
            continue
        if rel == "orthogonal" and sense <= S2_CONTRARY_MAX:
            # Deep contrary rather than mid-band orthogonal — still keep, tag contrary
            kind = "sound_locked_contrary"
        elif rel in {"opposite", "contrary"}:
            kind = "sound_locked_contrary"
        else:
            kind = "sound_locked_orthogonal"
        bridges.append(
            {
                "text": t[:280],
                "work_title": h.get("work_title") or h.get("source") or "",
                "table": h.get("table"),
                "id": h.get("id"),
                "sense_to_ask": round(sense, 3),
                "sound_score": round(sound, 3),
                "kind": kind,
                "label": (
                    "Sounds like your Ask — meaning sits aside"
                    if kind == "sound_locked_orthogonal"
                    else "Sounds like your Ask — meaning pushes the other way"
                ),
            }
        )

    bridges.sort(key=lambda b: (-(b["sound_score"]), abs(b["sense_to_ask"])))
    return {
        "ask": ask,
        "relation": rel,
        "sound_min": sound_min,
        "sense_max": sense_max,
        "thesis": (
            "These lines rhyme or cadence with your Ask even though their "
            "meaning sits apart from it — worth a second look."
        ),
        "note": "Shown on contrary / aside axes only.",
        "bridges": bridges,
        "count": len(bridges),
    }


def score_echo_fanout(
    *,
    seed_text: str,
    ask: str,
    neighbors: list[dict[str, Any]],
    axes: list[str] | None = None,
) -> dict[str, Any]:
    """
    Runtime Echo lens: MiniLM re-entry on similar / contrary / orthogonal bands.

    `axes` filters which Sense relations to keep (default: all three + irony).
    Non-echo hops (strong Sound, middling Sense-to-Ask) stay visible by default.
    """
    import ml
    import torch.nn.functional as F

    want = set(axes or ["similar", "opposite", "orthogonal", "irony"])
    seed = (seed_text or "").strip() or " "
    motif = (ask or "").strip() or seed
    texts = [seed, motif]
    rows: list[dict[str, Any]] = []
    for n in neighbors:
        t = (
            str(n.get("match_text") or n.get("text") or n.get("full_text") or "")
            .strip()
        )
        if not t:
            continue
        rows.append(n)
        texts.append(t)
    if not rows:
        return {
            "thesis": "The Sound must seem an Echo to the Sense.",
            "seed": seed_text,
            "ask": ask,
            "axes": sorted(want),
            "hops": [],
            "note": (
                "Non-echo (~S1): strong Sound with middling Sense-to-Ask — "
                "kept so you can inspect failed re-entry."
            ),
        }

    vecs = ml.embed(texts).detach().cpu()
    if vecs.ndim == 1:
        vecs = vecs.unsqueeze(0)
    seed_v, ask_v = vecs[0], vecs[1]
    hops: list[dict[str, Any]] = []
    for i, n in enumerate(rows):
        nv = vecs[2 + i]
        s_seed = float(F.cosine_similarity(seed_v.unsqueeze(0), nv.unsqueeze(0)).item())
        s_ask = float(F.cosine_similarity(ask_v.unsqueeze(0), nv.unsqueeze(0)).item())
        sound = n.get("similarity")
        sound_f = float(sound) if sound is not None else None
        verdict = classify_hop(
            sense_to_seed=s_seed,
            sense_to_ask=s_ask,
            sound_score=sound_f,
        )
        axis = hop_axis(verdict)
        # Filter by researcher-selected Sense axes (non-echo → orthogonal).
        if verdict == "ironic_sound" and "irony" not in want and "orthogonal" not in want:
            continue
        if axis == "similar" and "similar" not in want:
            continue
        if axis == "opposite" and "opposite" not in want:
            continue
        if axis == "orthogonal" and "orthogonal" not in want and verdict != "ironic_sound":
            continue
        if verdict == "orphan_sound" and "orphan" not in want:
            continue

        hops.append(
            {
                "text": str(n.get("match_text") or n.get("text") or "")[:240],
                "work_title": n.get("work_title") or n.get("source") or "",
                "table": n.get("table"),
                "id": n.get("id"),
                "sense_to_seed": round(s_seed, 3),
                "sense_to_ask": round(s_ask, 3),
                "sound_score": round(sound_f, 3) if sound_f is not None else None,
                "verdict": verdict,
                "axis": axis,
                "label": hop_label(verdict),
                "parallelism": hop_parallelism(verdict),
            }
        )

    order = {
        "echo_similar": 0,
        "echo_contrary": 1,
        "echo_contradictory": 2,
        "ironic_sound": 3,
        "bridge_out": 4,
        "orphan_sound": 5,
    }
    hops.sort(key=lambda h: (order.get(h["verdict"], 9), -(h.get("sound_score") or 0)))
    return {
        "thesis": "The Sound must seem an Echo to the Sense.",
        "seed": seed_text,
        "ask": ask,
        "axes": sorted(want),
        "note": (
            "Non-echo hops (strong Sound, middling Sense-to-Ask) stay visible — "
            "inspect failed re-entry; not a verse-quality label."
        ),
        "hops": hops,
        "counts": {
            v: sum(1 for h in hops if h["verdict"] == v)
            for v in (
                "echo_similar",
                "echo_contrary",
                "echo_contradictory",
                "ironic_sound",
                "orphan_sound",
                "bridge_out",
            )
        },
    }


def _hit_display_text(hit: dict[str, Any]) -> str:
    return str(
        hit.get("match_text")
        or hit.get("full_text")
        or hit.get("text")
        or ""
    ).strip()


def _display_lines(text: str) -> list[str]:
    return [ln.strip() for ln in str(text or "").splitlines() if ln.strip()]


def sound_bind_of(hit: dict[str, Any]) -> tuple[str, int]:
    """Reading unit on the card: line, couplet, or triplet. Not a Sense rank.

    Triplet = three consecutive lines that share one end-rhyme (aaa), or an
    explicit scheme label \"triplet\". A 3+ line display or aba/aab is not.
    """
    unit = hit.get("display_unit") if isinstance(hit.get("display_unit"), dict) else {}
    scheme_raw = str(unit.get("rhyme_scheme") or "").strip()
    scheme_key = scheme_raw.upper().replace(" ", "").replace("-", "")
    # "8-line (ababcdcd)" → ABABCDCD; "triplet" → TRIPLET
    m = re.search(r"\(([a-z]+)\)", scheme_raw, flags=re.I)
    pattern = (m.group(1) if m else "").upper()
    lines = _display_lines(_hit_display_text(hit))

    if scheme_key == "TRIPLET" or pattern == "AAA":
        return "triplet", 3
    if scheme_key in {"COUPLET", "AA", "HEROICCOUPLET"} or pattern == "AA":
        return "couplet", 2

    try:
        from prosody_analyzer import lines_rhyme

        if (
            len(lines) >= 3
            and lines_rhyme(lines[0], lines[1])
            and lines_rhyme(lines[1], lines[2])
        ):
            return "triplet", 3
        if len(lines) >= 2 and lines_rhyme(lines[0], lines[1]):
            return "couplet", 2
    except Exception:
        pass

    # Display cell of two verse lines without a confirmed chime — still a couplet
    # reading unit when the backend named it so; otherwise leave as a line.
    n = int(unit.get("line_count") or 0)
    rhyme_unit = int(unit.get("rhyme_unit") or 0)
    if n == 2 or rhyme_unit == 2:
        return "couplet", 2
    return "line", 1


def bind_sense_hits(hits: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Keep Sense order. Drop a later card whose first line already sits in an earlier unit."""
    kept: list[dict[str, Any]] = []
    covered: list[set[str]] = []
    for hit in hits:
        row = dict(hit)
        bind, bind_n = sound_bind_of(row)
        row["sound_bind"] = bind
        row["sound_bind_n"] = bind_n
        text = _hit_display_text(row)
        lines = {ln.lower() for ln in _display_lines(text)}
        first = next((ln.lower() for ln in _display_lines(text)), "")
        if first and any(first in blk for blk in covered):
            continue
        kept.append(row)
        if lines:
            covered.append(lines)
    return kept


def classify_sense_hit_sound(
    *,
    relation: str,
    sense_to_ask: float,
    sound_score: float,
) -> tuple[str, str]:
    """Sound reads a Sense-retrieved hit. Does not change Sense rank.

    Returns (role, plain-English label).
    """
    rel = (relation or "similar").lower()
    sound = float(sound_score)
    lock = sound >= IRONIC_SOUND_MIN
    weak = sound < ORPHAN_SOUND_MAX
    _ = sense_to_ask  # Sense score stays on the card; labels follow the Ask axis.

    if rel in {"opposite", "contrary"}:
        if lock:
            return "echo_contrary", "Opposite idea — still sounds alike"
        if weak:
            return "sense_only", "Opposite idea — cadence does not lock"
        return "muted_sound", "Opposite idea — weak cadence kinship"

    if rel in {"orthogonal", "~s1"}:
        if lock:
            return "bridge_out", "Idea sits aside — cadence still locks"
        if weak:
            return "sense_only", "Idea sits aside — cadence does not lock"
        return "muted_sound", "Idea sits aside — weak cadence kinship"

    if lock:
        return "echo_fit", "Meaning matches — cadence also locks"
    if weak:
        return "sense_only", "Meaning matches — cadence does not"
    return "muted_sound", "Meaning matches — weak cadence kinship"


def _active_sound_scorer() -> tuple[Any, Any, Any]:
    try:
        from training import round as train_round

        active = train_round.load_active_round()
    except Exception:
        active = None
    ranker = (active or {}).get("sound_ranker") if active else None
    if not isinstance(ranker, dict) or not ranker.get("weights"):
        ranker = None
    weights = (active or {}).get("sound_weights") if active else None
    prior = (active or {}).get("rhyme_prior") if active else None
    return ranker, weights, prior


def annotate_sense_hits_with_sound(
    ask: str,
    hits: list[dict[str, Any]],
    *,
    relation: str = "similar",
    limit: int = 16,
    score: bool = True,
) -> list[dict[str, Any]]:
    """Sense order stays. Sound labels the list and binds couplet/triplet units.

    No blended rank: MiniLM similarity is untouched. Sound may drop a later
    hit already shown inside an earlier couplet/triplet card.
    """
    bound = bind_sense_hits(list(hits))
    motif = (ask or "").strip()
    if not score or not motif or not bound:
        return bound

    import prosody_analyzer

    ranker, weights, prior = _active_sound_scorer()
    scan_prior = None
    try:
        from training import round as train_round

        active = train_round.load_active_round()
        sp = (active or {}).get("scansion_prior")
        if isinstance(sp, dict) and (sp.get("by_form") or sp.get("follow")):
            scan_prior = sp
    except Exception:
        scan_prior = None
    try:
        q_pros = prosody_analyzer.analyze_prosody(motif, include_phoneme_sequence=True)
    except Exception:
        return bound

    verse_ask = len(motif.split()) <= 30
    tapes: list[Any] = []
    out: list[dict[str, Any]] = []
    for i, hit in enumerate(bound):
        row = dict(hit)
        if i >= max(1, int(limit)):
            out.append(row)
            continue
        text = _hit_display_text(row)
        if not text:
            out.append(row)
            continue
        try:
            sound = float(
                prosody_analyzer.phonetic_similarity(
                    q_pros,
                    text,
                    poetic=True,
                    sound_weights=weights,
                    rhyme_prior=prior,
                    sound_ranker=ranker,
                    scansion_prior=scan_prior,
                )
            )
        except Exception:
            sound = 0.0
        role, label = classify_sense_hit_sound(
            relation=relation,
            sense_to_ask=float(row.get("similarity") or 0.0),
            sound_score=sound,
        )
        row["sound_to_ask"] = round(sound, 3)
        row["sound_role"] = role
        row["sound_label"] = label
        if verse_ask:
            try:
                from training.sound_tape import (
                    box_labels,
                    line_tape,
                    tape_overlap,
                    tension_boxes,
                )

                seed_t = line_tape(
                    text=motif, meter="iambic", scansion_prior=scan_prior
                )
                hit_t = line_tape(
                    text=text,
                    meter=str(row.get("meter") or "iambic"),
                    scansion_prior=scan_prior,
                )
                ov = tape_overlap(seed_t, hit_t)
                keys = tension_boxes(ov, sound_role=role, sound_score=sound)
                labs = box_labels(keys)
                if labs:
                    row["sound_boxes"] = labs
                tapes.append((row, hit_t))
            except Exception:
                tapes.append((row, None))
        out.append(row)

    # Among Sense hits, shared tape with a peer that sits on another axis
    # is the opportunity: same cadence structure, different implication.
    if len(tapes) >= 2:
        try:
            from training.sound_tape import box_labels, tape_overlap, tension_boxes

            for i, (row_i, t_i) in enumerate(tapes):
                if t_i is None:
                    continue
                best = 0.0
                for j, (row_j, t_j) in enumerate(tapes):
                    if i == j or t_j is None:
                        continue
                    ov = tape_overlap(t_i, t_j)
                    best = max(best, float(ov.get("poetic") or 0))
                    if (
                        row_i.get("sound_role") != row_j.get("sound_role")
                        and float(ov.get("poetic") or 0) >= 0.35
                    ):
                        keys = tension_boxes(
                            ov,
                            sound_role="bridge_out",
                            sound_score=float(row_i.get("sound_to_ask") or 0),
                        )
                        extra = box_labels(keys)
                        have = list(row_i.get("sound_boxes") or [])
                        for lab in extra:
                            if lab not in have:
                                have.append(lab)
                        if have:
                            row_i["sound_boxes"] = have
        except Exception:
            pass
    return out
