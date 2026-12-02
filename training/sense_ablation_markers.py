"""Sense IR ablation registry — markers only (no live desk behavior).

Summary draft: ``SENSE_IR_ABLATIONS.md`` (pipeline + subphases §3).
Cuts follow invent → pull → sift → window → claim. Primary metric protocol:
leave-one-out of each *stage* vs full desk (A2). Subphases are documented
complexity — optional nested diagnostics later, not default matrix rows.

Ollama full-desk Asks cost ~4–5 minutes each. Prefer A0/A1 day-to-day;
sample Asks for A2+; do not explode the matrix.

**How to run (Contrary nested gates — wired):** see README § *Contrary ablation
eval notes* / SENSE_IR_ABLATIONS.md §3.3 A5 nested. Quick start::

    SCRIBLER_CONTRARY_ABLATION=weak_anti python -m training.eval_pipeline \\
      --mode full --relations opposite
    CONTRARY_CE_SHADOW=1 ./run_api.sh   # terminal @@C7 CE SHADOW + JSONL

**Fine-tuning harvest (logging only — no claim/rank change):** A2 full
Contrary eval appends human lines stamped ``[##fine-tuning-log] <label>``
to ``training/out/pipeline_eval/<run>/fine_tuning_candidates.txt`` (also
stderr). Labels include ``foil_zero_hold``, ``motif_surface_polysemy``,
``non_ranked_aside``, ``aside_reason_tally``, etc. Candidate bag for a later
Motif-sense annotation → CE/gte FT pass (C7); not a live desk gate. See
``SENSE_IR_ABLATIONS.md`` §3.3 note 5.

**Similar bars (not ablations):** consideration ``claim_sim`` ≈ 0.40 vs
unsupported Matches ``UNSUPPORTED_APPROVE_SIM`` = 0.55 — see README.
"""

from __future__ import annotations

from typing import Any, TypedDict


class AblationSpec(TypedDict):
    id: str
    title: str
    kind: str  # baseline | ablation | future
    needs_ollama: bool
    pipeline_stage: str
    story_chapter: str
    hypothesis: str
    subphases: str  # named complexity inside the stage (not separate cuts)
    hook: str  # where to cut later (human pointer, not a flag yet)


# Planned matrix — keep small. IDs are stable for docs/comments.
SENSE_ABLATIONS: list[AblationSpec] = [
    {
        "id": "A0_pad_pool",
        "title": "Pad-pool embedding cliff",
        "kind": "baseline",
        "needs_ollama": False,
        "pipeline_stage": "embedding_only",
        "story_chapter": "Bare Ask-cosine is not Motif IR",
        "hypothesis": "Gold Ask↔passage nearness without corpus dig.",
        "subphases": "n/a",
        "hook": "training.eval_sense_pad",
    },
    {
        "id": "A1_retrieval",
        "title": "Corpus retrieve (no dig)",
        "kind": "baseline",
        "needs_ollama": False,
        "pipeline_stage": "pull_without_invent",
        "story_chapter": "Bare Ask-cosine is not Motif IR",
        "hypothesis": (
            "gte-small corpus Matches vs gold without invent/widen dig. "
            "Default relations=similar. If --relations opposite: still "
            "search_literature Ask-corpus — NOT live Motif-only Contrary "
            "(contrary_probe_only). Use A2_full for real Contrary Hit/MRR."
        ),
        "subphases": "n/a",
        "hook": "training.eval_pipeline --mode retrieval  # defaults similar",
    },
    {
        "id": "A2_full",
        "title": "Full Research desk",
        "kind": "baseline",
        "needs_ollama": True,
        "pipeline_stage": "full_pipeline",
        "story_chapter": "Full Motif machinery under freeze",
        "hypothesis": (
            "Live LangGraph desk (invent + pull + window + claim) vs gold. "
            "Contrary = Motif invent→probe→evidence (A5 path), not A1 opposite. "
            "Also emits [##fine-tuning-log] harvest for non-ranked asides / "
            "zero-hold foils (C7 candidates; logging only)."
        ),
        "subphases": "full pipeline — see SENSE_IR_ABLATIONS.md §3",
        "hook": "training.eval_pipeline --mode full  # sample Asks; FT harvest",
    },
    {
        "id": "A3_no_synonym_invent",
        "title": "− Same-side synonym / Motif-fork invent",
        "kind": "ablation",
        "needs_ollama": True,
        "pipeline_stage": "same_side_invent",
        "story_chapter": "Synonym invent seats sterile modern Asks",
        "hypothesis": (
            "Without Motif-fork invent (and its verify/archive chain), sterile "
            "modern Asks lose period Motif seats (e.g. unify→unite/union)."
        ),
        "subphases": (
            "invent → ECCO correct → same_meaning verify → archive-sense → "
            "refill → shape/fan → probe retrieve → cue-strip/cap"
        ),
        "hook": "research_graph._similar_period_forks_verified / _llm_period_forks",
    },
    {
        "id": "A4_no_period_pull",
        "title": "− Period material pull (ECCO / DNB channels)",
        "kind": "ablation",
        "needs_ollama": False,
        "pipeline_stage": "period_pull",
        "story_chapter": "Period pull channels feed the sift stack",
        "hypothesis": (
            "Without ECCO period_vocab and/or DNB alias widen, period/entity "
            "material never enters pull→sift. ECCO vs DNB = strata/sub-cuts."
        ),
        "subphases": (
            "ECCO: bank load → period_vocab neighbors → sift → retrieve; "
            "DNB: resolve aliases → widen_ok → dnb_alias_hold"
        ),
        "hook": (
            "research_graph._hf_word_bank (ECCO) / _dnb_alias_queries; "
            "optional sub-cuts A4_ecco / A4_dnb when wiring"
        ),
    },
    {
        "id": "A5_no_concept_poles",
        "title": "− Conceptual poles (Contrary invent + evidence)",
        "kind": "ablation",
        "needs_ollama": True,
        "pipeline_stage": "opposite_side_invent",
        "story_chapter": "Conceptual reckoning makes Contrary Motif IR",
        "hypothesis": (
            "Without concept invent+verify+evidence tiers, Contrary collapses "
            "toward embedding-only/Ask-only opposition (not Motif poles)."
        ),
        "subphases": (
            "hand map → Ask synonym → senses/direct antonym → characteristic "
            "poles → parse → neighbor filter → kind verify → Motif-only probe "
            "(cue-not-query; archive_probe) → evidence tiers → soft garbage / "
            "remainder regex → CE shortlist → reinvent. "
            "Nested gate diagnostics (not default matrix rows): see "
            "CONTRARY_GATE_ABLATIONS / SCRIBLER_CONTRARY_ABLATION. "
            "Do NOT promote each subphase to a full-desk matrix row."
        ),
        "hook": (
            "research_graph._llm_contrary_concepts / _verify_contrary_concepts / "
            "_retrieve_contrary_concept_hits / _evaluate_contrary_hit / "
            "_hit_contrary_claim_worthy; eval: --mode full --relations opposite; "
            "gate skip: SCRIBLER_CONTRARY_ABLATION=weak_anti,ask_surface,…"
        ),
    },

    {
        "id": "A6_no_window_gen",
        "title": "− Window generation (sentence · verse unit)",
        "kind": "ablation",
        "needs_ollama": False,
        "pipeline_stage": "window_generation",
        "story_chapter": "Window defines the scored Motif unit",
        "hypothesis": (
            "Without Motif-sentence lock (prose/note) and verse rhyme-unit / "
            "couplet expansion, swamp heads or seed lines outrank the Motif unit."
        ),
        "subphases": (
            "verse: rhyme cell + strong-stop + crumb coalesce; "
            "prose: Motif sentence + mid-sentence heal + unswamp; "
            "notes: display ±neighbor / score Motif sentence only"
        ),
        "hook": (
            "scriblerus_search.score_window_for_ask / unswamp_ask_cosine / "
            "expand_verse_rhyme_unit; research_graph._focus_hit_display_to_motif"
        ),
    },
    {
        "id": "A7_irony",
        "title": "Irony / Satiric retrieve (future)",
        "kind": "future",
        "needs_ollama": False,
        "pipeline_stage": "irony_channel",
        "story_chapter": "Irony — annotation exists; retrieve not built",
        "hypothesis": "Pad Satiric stratum only until a desk irony path exists.",
        "subphases": "annotation stratum only",
        "hook": "Sense pad satiric flag; no live retrieve gate yet",
    },
]


# Nested Contrary gate cuts (A5 diagnostics). Set
# SCRIBLER_CONTRARY_ABLATION=weak_anti[,ask_surface,…] to null that gate on
# the live desk for a sampled leave-one-out. Unit tests use the same env.
# Default empty = production behavior. Do not set from the UI.
# Other switches that are NOT skip-lists (each is OFF by default):
#   CONTRARY_MOTIF_LEX_ASK_MAX=0.08  restore the old Ask-cosine band (a cutoff
#                                    Contrary no longer uses by default)
#   SCRIBLER_HITL_REPLAY=1           seed Asks with past agreed Keeps/Drops (oracle)
CONTRARY_GATE_ABLATIONS: list[dict[str, str]] = [
    {
        "id": "weak_anti",
        "title": "− Weak anti-paraphrase (associative invent junk)",
        "hook": "research_graph._contrary_pole_weak_anti_paraphrase",
        "hypothesis": (
            "Without weak anti, horticulture→fermentation seats; measure how "
            "often associative invent pollutes Motif foils (leaden→golden age "
            "must still promote via phrase-foil even with gate on)."
        ),
    },
    {
        "id": "foreign_axis",
        "title": "− Foreign WN antonym-axis block",
        "hook": "research_graph._contrary_pole_foreign_antonym_axis",
        "hypothesis": (
            "Without foreign-axis, denial under initiation / off-hub Motifs "
            "may Motif-name; measure Motif flood vs true foils."
        ),
    },
    {
        "id": "ask_surface",
        "title": "− Ask-surface contrast lane + sift protect",
        "hook": (
            "research_graph._retrieve_ask_surface_contrary_hits / "
            "_hit_body_ask_surface_contrastive"
        ),
        "hypothesis": (
            "Without ask-surface protect, 'No light, but rather…' parks as "
            "motif_claim_thin under soft/CE Motif-lemma sift."
        ),
    },
    {
        "id": "user_kept_trust",
        "title": "− Trust in reader-Kept foils (re-vet them like invents)",
        "hook": "research_graph._stamp_user_kept / roster done()",
        "hypothesis": (
            "A Kept foil skips the foil-level gates and the session reject bag. "
            "Skipping that trust measures how many Kept foils the automated "
            "gates would have rejected, and how many lines each then holds."
        ),
    },
    {
        "id": "period_foil_ask_blind",
        "title": "− Ask-blind period translation (old Ask-aware prompt)",
        "hook": "research_graph._periodize_archive_absent_foil",
        "hypothesis": (
            "Naming the Ask in the period-translation prompt makes the 3B "
            "model return the Ask's synonyms (even the Ask itself), which the "
            "Motif-end gate then rejects, leaving an archive-absent modern "
            "foil with no period parallel. Skipping this restores that prompt."
        ),
    },
    {
        "id": "ask_ce_rank",
        "title": "− Ask-conditioned cross-encoder ranking",
        "hook": "research_graph._stamp_contrary_ask_ce / _contrary_cap_sort_key",
        "hypothesis": (
            "Lines are ordered by a cross-encoder reading '{foil}: opposite "
            "of {ask}' against the line (no verifier sentence, no cutoff). "
            "Skipping it restores the old order. Rank only: compare "
            "precision@k against your Keep/Drop line labels, not held counts."
        ),
    },
    {
        "id": "verify_echo_retry",
        "title": "− One-candidate re-ask when the batch echoes a template",
        "hook": "research_graph._verify_contrary_concepts",
        "hypothesis": (
            "In a batch the small verifier sometimes writes one sentence for "
            "every candidate. Re-asking only those candidates alone removes "
            "the copy. Skipping this is variant 1 (batch free sentence)."
        ),
    },
    {
        "id": "multiword_hyphen_check",
        "title": "− Hyphen/space down-check for multiword foils",
        "hook": "research_graph._pole_lexical_variants / weak_anti / same_polarity",
        "hypothesis": (
            "A multiword foil that fails as spelled gets a second look on its "
            "other surface (down to earth ↔ down-to-earth). Without it, a "
            "hyphenated compound is scored as one token and dropped as a weak "
            "anti-paraphrase, and the spaced form is read as archive-absent."
        ),
    },
    {
        "id": "period_child_closer_to_foil",
        "title": "− Relative-closeness evidence for period children",
        "hook": "research_graph._periodize_child_inherits_motif_end",
        "hypothesis": (
            "WordNet cannot certify idiom/polyseme parallels, so period "
            "children like downright for down to earth are rejected. The "
            "relative test (nearer the foil than the Ask, no floor) seats "
            "them. Skipping it restores WordNet-only evidence."
        ),
    },
    {
        "id": "phrase_foil",
        "title": "− Phrase-foil promote (doc-only; always on in code)",
        "hook": "research_graph._contrary_promote_phrase_foil",
        "hypothesis": (
            "Bare period heads (golden under leaden age) need head-swap "
            "rebuild; turning promote off collapses classical X-age desks. "
            "No env skip yet — unit-test the helper directly."
        ),
    },
]


# Legacy id aliases from the first marker pass (docs / comments may still cite).
_LEGACY_IDS: dict[str, str] = {
    "A3_no_period_fork": "A3_no_synonym_invent",
    "A4_no_dnb": "A4_no_period_pull",
    "A5_no_motif_window": "A6_no_window_gen",
    "A6_no_neighbor_filters": "A4_no_period_pull",  # sift hygiene under period pull
}


def ablation_by_id(ablation_id: str) -> AblationSpec | None:
    key = _LEGACY_IDS.get(ablation_id, ablation_id)
    for spec in SENSE_ABLATIONS:
        if spec["id"] == key:
            return spec
    return None


def list_runnable_now() -> list[AblationSpec]:
    """Baselines that already have runners — ablations are markers only."""
    return [s for s in SENSE_ABLATIONS if s["kind"] == "baseline"]


def narrative_order() -> list[AblationSpec]:
    """Story order for a single research thesis (not computation order)."""
    return list(SENSE_ABLATIONS)


def describe_matrix() -> list[dict[str, Any]]:
    return [dict(s) for s in SENSE_ABLATIONS]


def contrary_gate_ablations() -> list[dict[str, str]]:
    """A5 nested gate cuts for Contrary tests / sampled leave-one-out."""
    return [dict(g) for g in CONTRARY_GATE_ABLATIONS]
